"""Build the redistributable CC BY 4.0 sample from UCI's original zip."""

import gzip
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np


def prepare(source: Path) -> None:
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"
    ):
        raise ValueError("Unexpected Covertype archive")
    with (
        zipfile.ZipFile(source) as archive,
        gzip.open(archive.open("covtype.data.gz")) as rows,
    ):
        data = np.loadtxt(
            rows, delimiter=",", usecols=(0, 1, 2, 3, 4, 5, 6, 54), dtype=np.int16
        )
    ids = np.random.default_rng(315).permutation(len(data))[:220000]
    names = (
        "elevation",
        "aspect",
        "slope",
        "water_distance",
        "water_height",
        "road_distance",
        "hillshade",
    )
    np.savez_compressed(
        Path(__file__).with_name("covertype.npz"),
        **{
            "row_id": ids.astype(np.int32),
            **{name: data[ids, i] for i, name in enumerate(names)},
            "cover_type": data[ids, -1].astype(np.int8),
        },
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
