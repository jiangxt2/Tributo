"""Opt-in preparation of local, disjoint Studio example inputs."""

import hashlib
import io
import shutil
import tempfile
import zlib
from pathlib import Path
from threading import Lock
from typing import Literal
from urllib.request import Request, urlopen

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq
from fastapi import APIRouter

from . import catalog
from .tributo_platform_worker.contracts import PlatformError
from .tributo_platform_worker.training import GRIDS

SAMPLES = Path(__file__).with_name("samples")
COVER = [
    "aspect",
    "slope",
    "water_distance",
    "water_height",
    "road_distance",
    "hillshade",
]
UPLIFT = [f"f{i}" for i in range(12)]
SPLITS = {
    "train": (0, 100000),
    "validation": (100000, 120000),
    "inference": (120000, 220000),
}
CRITEO = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/2424920019e49d52d72c13ac1143ec5d53af276b/criteo-research-uplift-v2.1.csv.gz"
_LOCK = Lock()


def _uplift():
    limit = 8 * 1024 * 1024
    request = Request(CRITEO, headers={"Range": f"bytes=0-{limit - 1}"})
    with urlopen(request, timeout=30) as response:
        data = response.read(limit)
    if (
        hashlib.sha256(data).hexdigest()
        != "e6ff40fdeb1dc380204148cca1e0ea41a8480fc78da4035280643d84fc90a16b"
    ):
        raise ValueError("Unexpected Criteo data")
    raw = zlib.decompressobj(31).decompress(data, 80_000_000)
    source = csv.read_csv(io.BytesIO(raw[: raw.rindex(b"\n") + 1]))
    ids = np.random.default_rng(315).permutation(len(source))[:220000]
    return {
        "row_id": ids,
        **{key: source[key].to_numpy()[ids] for key in [*UPLIFT, "treatment", "visit"]},
    }


def _prepare(folder: Path, uplift: bool):
    if uplift:
        columns = _uplift()
        columns["label"] = columns.pop("visit").astype(np.int64)
        columns["treatment"] = columns["treatment"].astype(np.int64)
    else:
        with np.load(SAMPLES / "covertype.npz", allow_pickle=False) as archive:
            columns = dict(archive)
        label = columns["label"] = (columns.pop("cover_type") == 2).astype(np.int64)
        columns["positive"] = label * (
            np.random.default_rng(315).random(len(label)) < 0.5
        )
        columns["elevation"] = columns["elevation"].astype(np.float32)
    features = UPLIFT if uplift else [*COVER, "elevation"]
    for key in features:
        values = columns[key].astype(np.float64)
        train = values[:100000]
        columns[key] = ((values - train.mean()) / train.std()).astype(np.float32)
    if not uplift:
        # Semi-synthetic uplift with randomized assignment and a feature-dependent effect.
        rng = np.random.default_rng(330)
        treatment = rng.integers(0, 2, len(columns["row_id"]), dtype=np.int64)
        baseline = 0.35 + 0.12 * np.tanh(columns["elevation"])
        effect = 0.08 + 0.15 * np.tanh(columns["slope"])
        columns["treatment"] = treatment
        columns["outcome"] = (
            rng.random(len(treatment)) < baseline + treatment * effect
        ).astype(np.int64)
    table = pa.table(columns)
    for name, (start, end) in SPLITS.items():
        part = table.slice(start, end - start)
        if name == "inference":
            targets = [
                "row_id",
                "label",
                "treatment",
                *([] if uplift else ["elevation", "positive", "outcome"]),
            ]
            pq.write_table(
                part.select(targets), folder / "truth.parquet", compression="zstd"
            )
            part = part.select(["row_id", *features])
        pq.write_table(
            part, folder / f"{name}.parquet", compression="zstd", row_group_size=10000
        )
    shutil.copyfile(SAMPLES / "NOTICE.md", folder / "NOTICE.md")


def _example_folder(root: Path, uplift: bool) -> Path:
    return root / ("criteo-v1" if uplift else "covertype-v2")


def prepare(root: Path, uplift: bool, accepted: bool) -> Path:
    folder = _example_folder(root, uplift)
    with _LOCK:
        if folder.is_dir():
            if not uplift and not (folder / "truth.parquet").exists():
                with tempfile.TemporaryDirectory(dir=root) as temporary:
                    _prepare(Path(temporary), False)
                    (Path(temporary) / "truth.parquet").rename(folder / "truth.parquet")
            return folder
        if uplift and not accepted:
            raise PlatformError("Accept the Criteo data license first.", 422)
        try:
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=root) as temporary:
                staged = Path(temporary) / "data"
                staged.mkdir()
                _prepare(staged, uplift)
                staged.rename(folder)
        except (OSError, ValueError, zlib.error) as exc:
            raise PlatformError(
                "Could not prepare the example data. Check network and disk access.",
                503,
            ) from exc
    return folder


def features_for(name, *, criteo=False):
    if criteo:
        return UPLIFT
    return COVER if name == "linear_regression" else [*COVER, "elevation"]


def recipe(detail: catalog.AlgorithmDetail, folder: Path):
    name = detail.name
    features = features_for(name, criteo=folder.name == "criteo-v1")
    config = detail.example
    label = "label"
    if name == "x_learner":
        if folder.name != "criteo-v1":
            label = "outcome"
        config["data"].update(feature_columns=features, outcome_col=label)
        features = [*features, "treatment", "row_id"]
        config["training"]["num_rounds"] = 4
    elif name in ("dnn", "pu"):
        config["model"]["input_features"] = len(features)
        config["training"]["batch_size"] = 256
        if name == "pu":
            label = "positive"
            table = pq.read_table(
                folder / "train.parquet", columns=["label", "positive"]
            )
            unmarked = table["positive"].to_numpy() == 0
            config["loss"]["class_prior"] = float(
                table["label"].to_numpy()[unmarked].mean()
            )
    elif name in ("linear_regression", "logistic_regression", "kmeans"):
        config["feature_count"] = len(features)
        if name == "linear_regression":
            label = "elevation"
        elif name == "kmeans":
            config.update(n_clusters=4, max_iter=8)
    elif name == "random_forest":
        config["n_estimators"] = 12
    elif name == "xgboost":
        config["model"].update(max_depth=3, eval_metric=["logloss"])
    inputs = {}
    for role in detail.training.roles:
        if role.name not in ("train", "val", "validation"):
            continue
        path = folder / (
            "train.parquet" if role.name == "train" else "validation.parquet"
        )
        inputs[role.name] = {
            "ingestion": {
                "engine": "tributo.ray_data",
                "source": {"type": "parquet", "path": str(path)},
            },
            "features": features,
            **({"label": label} if detail.training.labeled else {}),
        }
    return {"config": config, "inputs": inputs, "grid": GRIDS[name]}


def example_routes(directory: Path, describe):
    root = directory / "examples"
    router = APIRouter(prefix="/examples")

    @router.get("")
    def datasets():
        result = []
        for uplift in (False, True):
            folder = _example_folder(root, uplift)
            ready = not uplift or folder.is_dir()
            preview = []
            if ready:
                folder = prepare(root, uplift, False)
                batch = next(
                    pq.ParquetFile(folder / "train.parquet").iter_batches(batch_size=3)
                )
                preview = batch.to_pylist()
            result.append(
                {
                    "name": "Criteo Uplift" if uplift else "Covertype",
                    "ready": ready,
                    "location": str(folder.absolute()),
                    "features": UPLIFT if uplift else [*COVER, "elevation"],
                    "preview": preview,
                    "algorithms": ["x_learner"]
                    if uplift
                    else [
                        "logistic_regression",
                        *(n for n in GRIDS if n != "logistic_regression"),
                    ],
                }
            )
        return result

    @router.post("/{name}")
    def example(
        name: str,
        accept_license: bool = False,
        dataset: Literal["covertype", "criteo"] = "covertype",
    ):
        if dataset == "criteo" and name != "x_learner":
            raise PlatformError("Criteo Uplift requires X-Learner.", 422)
        if name not in GRIDS:
            raise PlatformError("No example for this algorithm.", 404)
        detail = describe(name)
        if not detail.training:
            raise PlatformError("This algorithm is unavailable for training.", 422)
        return recipe(detail, prepare(root, dataset == "criteo", accept_license))

    return router


def validate_example(directory, name, inputs, config, tune):
    from tributo.training.config import apply_dot_overrides

    root = directory / "examples"
    criteo = (
        name == "x_learner" and config.get("data", {}).get("outcome_col") == "label"
    )
    folder = _example_folder(root, criteo)
    if (
        name != "x_learner"
        and "train" in inputs
        and getattr(inputs["train"].ingestion.source, "path", None)
        == str(root / "covertype-v1/train.parquet")
    ):
        folder = root / "covertype-v1"
    features = features_for(name, criteo=criteo)
    if name == "x_learner":
        if not criteo and config.get("data", {}).get("outcome_col") != "outcome":
            raise PlatformError("Use the original example inputs.", 422)
        features = [*features, "treatment", "row_id"]
    roles = {"train"}
    if name in ("dnn", "pu"):
        roles.add("val")
    if name == "xgboost":
        roles.add("validation")
    if name not in GRIDS or set(inputs) != roles:
        raise PlatformError("Use the original example inputs.", 422)
    for role, item in inputs.items():
        expected = folder / (
            "train.parquet" if role == "train" else "validation.parquet"
        )
        if (
            getattr(item.ingestion.source, "path", None) != str(expected)
            or not expected.is_file()
            or list(item.features) != features
        ):
            raise PlatformError("Use the original example inputs.", 422)
    if tune:
        key, values = GRIDS[name]
        registration = catalog.default_fit(name)
        for value in values:
            trial = apply_dot_overrides(config, {key: value})
            if not catalog.validate(registration, trial).valid:
                raise PlatformError("Invalid tuning configuration.", 422)
