"""Write and read the same eight rows through Tributo's data gateways."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import pyarrow as pa
import ray

from tributo.data import (
    CsvSourceConfig,
    IcebergSourceConfig,
    IngestionRequest,
    ParquetSourceConfig,
    RayDataHandle,
    SourceConfig,
    WriteMode,
    open_ingestion,
)
from tributo.data.writing import WriteRequest, default_write_gateway

ROWS = [
    {"id": index, "category": "east" if index % 2 else "west"} for index in range(1, 9)
]


def read_back(source: SourceConfig) -> None:
    with open_ingestion(IngestionRequest(source=source, engine="ray")) as opened:
        rows = sorted(opened.handle.dataset.take_all(), key=lambda row: row["id"])
        if rows != ROWS:
            raise RuntimeError("Read-back rows differ from the eight written rows")
        print(opened.handle.dataset.schema())
        print(f"Read back {len(rows)} rows. IDs and values match.")


def write_files(root: str) -> None:
    if not root.startswith("s3://"):
        root = str(Path(root).resolve())
        Path(root).mkdir(parents=True, exist_ok=False)
    handle = RayDataHandle(ray.data.from_arrow(pa.Table.from_pylist(ROWS)))
    for kind, source_type in (
        ("parquet", ParquetSourceConfig),
        ("csv", CsvSourceConfig),
    ):
        target = f"{root.rstrip('/')}/{kind}"
        receipt = default_write_gateway().execute(
            WriteRequest(
                engine="ray",
                target_kind=kind,
                target=target,
                mode=WriteMode.OVERWRITE,
                options={"compression": "zstd"} if kind == "parquet" else {},
            ),
            handle,
        )
        if not receipt.committed:
            raise RuntimeError(f"The {kind} write was not committed")
        print(
            json.dumps(
                {"format": kind, "committed": receipt.committed, "target": target}
            )
        )
        read_back(source_type(path=target))


def write_iceberg(workspace: Path) -> None:
    from pyiceberg.catalog import load_catalog

    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    properties = {
        "type": "sql",
        "uri": f"sqlite:///{workspace / 'catalog.db'}",
        "warehouse": (workspace / "warehouse").as_uri(),
    }
    catalog = load_catalog("tutorial", **properties)
    catalog.create_namespace("tutorial")
    receipt = default_write_gateway().execute(
        WriteRequest(
            engine="ray",
            target_kind="iceberg",
            target="tutorial.events",
            mode=WriteMode.OVERWRITE,
            runtime_options={
                "catalog_name": "tutorial",
                "catalog_properties": properties,
                "table_identifier": "tutorial.events",
            },
        ),
        RayDataHandle(ray.data.from_arrow(pa.Table.from_pylist(ROWS))),
    )
    if not receipt.committed:
        raise RuntimeError("The Iceberg write was not committed")
    print("Iceberg committed=True.")
    read_back(
        IcebergSourceConfig(
            catalog="tutorial",
            table="tutorial.events",
            catalog_properties=properties,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("files", "iceberg"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", choices=("local", "cluster"), default="local")
    args = parser.parse_args()
    print(f"Tributo {version('tributo')}; Ray {ray.__version__}.")
    if args.profile == "local":
        ray.init(address="local", num_cpus=2, include_dashboard=False)
    else:
        ray.init(address="auto")
    try:
        if args.format == "files":
            write_files(args.output)
        else:
            write_iceberg(Path(args.output))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
