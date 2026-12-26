"""A small vocabulary of diagnostics safe for Studio display and download."""

import logging
import re
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

Level = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
PREFIX = "TRIBUTO_EVENT "
MESSAGES = {
    "train": "Preparing training inputs",
    "fit": "Executing SDK training",
    "tune": "Starting serial tuning trials",
    "trial": "Trial completed",
    "best": "Selected best parameters",
    "bundle": "Verified training receipt",
    "predict": "Resolving inference plan",
    "batch": "Running batch inference",
    "rows": "Rows written",
    "fragments": "Output fragments",
    "evaluation": "Computing result metrics",
    "skipped": "Evaluation unavailable for this output",
    "published": "Publishing result",
    "failure": "Execution failed",
    "workers": "Workers",
    "actors": "Inference concurrency",
    "inputs": "Input roles",
    "transforms": "Planned input transformations",
    "preprocess": "Configured preprocessing steps",
    "fit_done": "SDK training finished",
    "scores": "Evaluation metrics returned",
    "write": "Writing prediction fragments",
    "external": "Publishing prediction output",
    "delivered": "Verified external output rows",
    "loaded": "Resolved inference plan",
    "training_rows": "Training rows",
    "features": "Input features",
    "starting_trial": "Trial started",
}


# Stage boundaries are part of the execution history even at a high diagnostic threshold.
STAGES = frozenset(
    (
        "train",
        "inputs",
        "preprocess",
        "transforms",
        "tune",
        "starting_trial",
        "trial",
        "best",
        "fit",
        "fit_done",
        "scores",
        "bundle",
        "predict",
        "loaded",
        "batch",
        "write",
        "external",
        "delivered",
        "evaluation",
        "published",
        "failure",
    )
)


def trace(error: Exception) -> None:
    """Report stack locations without exception messages, arguments or locals."""
    if not logging.getLogger("tributo").isEnabledFor(logging.ERROR):
        return
    for frame in traceback.extract_tb(error.__traceback__):
        name = Path(frame.filename).name
        if re.fullmatch(r"[\w.-]+\.py", name) and re.fullmatch(r"[\w<>]+", frame.name):
            print(f'  File "{name}", line {frame.lineno}, in {frame.name}', flush=True)


def event(code: str, count: int = 0, level: Level = "INFO") -> None:
    if code in STAGES or logging.getLogger("tributo").isEnabledFor(
        logging.getLevelName(level)
    ):
        print(
            f"{PREFIX}{datetime.now(UTC).isoformat()} {level} {code} {count}",
            flush=True,
        )
