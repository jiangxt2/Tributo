"""Start the Ray Train runtime used by Tributo training drivers."""

import os


def enable_ray_train_v2() -> None:
    # Ray 2.59 checks this when constructing a V2 Trainer and passes the value
    # from the driver to the controller and training workers.
    os.environ["RAY_TRAIN_V2_ENABLED"] = "1"
