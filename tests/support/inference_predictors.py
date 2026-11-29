"""Small importable Predictor used by the distributed inference test."""

import numpy as np


class IncrementPredictor:
    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {"prediction": inputs["id"] + 1}

    def close(self) -> None:
        pass
