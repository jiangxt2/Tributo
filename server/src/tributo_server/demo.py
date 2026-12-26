"""Optional chart-only fixtures. No jobs, models or credentials are created."""

from random import Random
from uuid import UUID

import sqlalchemy as sa

from .platform_store import PlatformStore, entities, revisions, upsert

DEMO_PROJECT = "_studio_demo"
DEMO_KIND = "overview_demo"
DEMO_ID = UUID("0d9d5325-36f6-4c64-9e6c-38ee56eb9d56")


def seed_demo(engine: sa.Engine) -> None:
    """Store a 30-day pattern once. Index 29 always represents today."""
    rng = Random(315)
    algorithms = (
        "xgboost",
        "lightgbm",
        "random_forest",
        "linear_regression",
        "logistic_regression",
        "kmeans",
        "dnn",
        "pu",
        "x_learner",
    )
    days = [
        {"training": {}, "prediction": {}, "algorithms": {}, "rows": 0}
        for _ in range(30)
    ]
    for kind, total in (("training", 120), ("prediction", 200)):
        for index in range(total):
            day = days[index if index < 30 else rng.randrange(30)]
            state = rng.choices(
                ("succeeded", "failed", "cancelled", "result_unconfirmed"),
                weights=(84, 9, 5, 2),
            )[0]
            counts = day[kind]
            counts[state] = counts.get(state, 0) + 1
            if kind == "training":
                name = (
                    algorithms[index]
                    if index < len(algorithms)
                    else rng.choices(
                        algorithms, weights=(26, 18, 14, 11, 10, 8, 6, 4, 3)
                    )[0]
                )
                usage = day["algorithms"]
                usage[name] = usage.get(name, 0) + 1
            elif state == "succeeded":
                day["rows"] += rng.randrange(500, 12000)

    key = {"project": DEMO_PROJECT, "kind": DEMO_KIND}
    with engine.begin() as connection:
        connection.execute(
            upsert(engine, entities)
            .values(**key, id=DEMO_ID, head=DEMO_ID)
            .on_conflict_do_nothing()
        )
        connection.execute(
            upsert(engine, revisions)
            .values(**key, entity=DEMO_ID, revision=DEMO_ID, payload={"days": days})
            .on_conflict_do_nothing()
        )


def demo_activity(engine: sa.Engine, days: int) -> list[dict]:
    payload = PlatformStore(engine, DEMO_PROJECT).read(DEMO_KIND, DEMO_ID)
    return payload["days"][-days:]
