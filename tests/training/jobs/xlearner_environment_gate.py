"""Exercise X-Learner environment checks inside a real Ray Data task."""

from __future__ import annotations

import numpy as np
import ray

from tributo.algorithms import validate_worker_environment
from tributo.algorithms.builtin.xgboost.dependency import validate_xgboost
from tributo.algorithms.builtin.xlearner.algorithm import _pseudo_batch
from tributo.algorithms.builtin.xlearner.descriptor import X_LEARNER_DESCRIPTOR


def main() -> None:
    ray.init(address="auto")
    try:
        expected_xgboost = validate_xgboost()
        import xgboost

        features = np.asarray([[0.0], [1.0]], dtype=np.float32)
        labels = np.asarray([0.0, 1.0], dtype=np.float32)
        model = xgboost.train(
            {"objective": "reg:squarederror", "nthread": 1},
            xgboost.DMatrix(features, label=labels),
            num_boost_round=1,
        )
        environment = X_LEARNER_DESCRIPTOR.registration.environment
        expected_versions = validate_worker_environment(environment)
        kwargs = {
            "feature_names": ("feature",),
            "outcome_name": "outcome",
            "booster_raw": bytes(model.save_raw(raw_format="ubj")),
            "treated": False,
            "environment": environment,
            "expected_versions": expected_versions,
            "expected_xgboost": expected_xgboost,
        }
        data = ray.data.from_items(
            [{"feature": 0.0, "outcome": 0.0}, {"feature": 1.0, "outcome": 1.0}]
        )
        output = data.map_batches(
            _pseudo_batch, batch_format="pandas", fn_kwargs=kwargs
        )
        rows = output.take_all()
        assert len(rows) == 2 and all("__tributo_xlearner_label" in row for row in rows)

        drifted = {**expected_xgboost, "tributo": "0.0.0"}
        bad = data.map_batches(
            _pseudo_batch,
            batch_format="pandas",
            fn_kwargs={**kwargs, "expected_xgboost": drifted},
        )
        try:
            bad.take_all()
        except Exception as exc:
            assert "differs from driver" in str(exc), str(exc)
        else:
            raise AssertionError("Ray Data task accepted a mismatched environment")
        print("X-Learner Ray Data environment check passed", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
