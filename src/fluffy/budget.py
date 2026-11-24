"""Size a single curriculum stage from its prepared training indices."""

import argparse
import json
import math
from pathlib import Path

from .shards import Corpus


def budget(indices, world, batch, accumulate, passes, rate):
    corpus = Corpus(indices)
    ticks = sum(row["ticks"] for _, row in corpus.entries)
    sessions = len(corpus)
    global_sessions = world * batch * accumulate
    steps = math.ceil(sessions * passes / global_sessions)
    expected_ticks = steps * global_sessions * ticks / sessions
    return {
        "indexed_sessions": sessions,
        "indexed_hours": ticks / 45000,
        "global_sessions_per_update": global_sessions,
        "expected_ticks_per_update": global_sessions * ticks / sessions,
        "steps": steps,
        "expected_exposure_hours": expected_ticks / 45000,
        "training_wall_hours": expected_ticks / (3600 * rate) if rate else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-data", type=Path, nargs="+", required=True)
    p.add_argument("--world", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--passes", type=float, default=1.0)
    p.add_argument(
        "--ticks-per-second", type=float, help="Measured aggregate valid ticks/s"
    )
    a = p.parse_args()
    if (
        min(a.world, a.batch, a.accumulate) <= 0
        or not math.isfinite(a.passes)
        or a.passes <= 0
        or (
            a.ticks_per_second is not None
            and (not math.isfinite(a.ticks_per_second) or a.ticks_per_second <= 0)
        )
    ):
        p.error("Budgets and throughput must be positive and finite")
    print(
        json.dumps(
            budget(
                a.train_data,
                a.world,
                a.batch,
                a.accumulate,
                a.passes,
                a.ticks_per_second,
            ),
            indent=2,
        )
    )
