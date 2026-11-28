"""Single-voice minute coverage with independent clock values and a fresh development panel."""

import argparse
import hashlib

from .clause_data import render
from .corpus import inventory, partition
from .schedule_voice_minutes import cases
from .voice_text import reply

TRAIN = tuple(
    f"train-minute-{field}-{half}"
    for field in ("opening", "closing")
    for half in ("am", "pm")
)
FRESH = "development-minute-coverage"


def design():
    historical = {v for _, a, b in cases() for v in (a, b)}
    historical.update(f"18:{m}" for m in (13, 14, 16, 17, 18, 19))
    existing = set(inventory("train", "opening")) | set(
        inventory("development", "opening")
    )
    train = {s: [] for s in TRAIN}
    fresh = []
    for m in range(60):
        clocks = [f"{h:02d}:{m:02d}" for h in range(24)]

        def rank(v):
            return hashlib.sha256(("fluffy-minute-coverage-01/" + v).encode()).digest()

        held = sorted(
            (
                v
                for v in clocks
                if partition(v) == "development"
                and v not in historical
                and v not in existing
            ),
            key=rank,
        )
        if held:
            fresh.append((len(fresh) % 2, held[0]))
        for h in range(2):
            pool = [
                v
                for v in clocks[12 * h : 12 * h + 12]
                if partition(v) == "train" and v not in historical
            ]
            # Give preference to clocks absent from the previous five-minute curriculum.
            chosen = sorted(pool, key=lambda v: (v in existing, rank(v)))[:2]
            if len(chosen) != 2:
                raise ValueError(
                    f"Insufficient training clocks for minute {m}, half {h}"
                )
            for field in range(2):
                train[TRAIN[field * 2 + h]].extend((field, v) for v in chosen)
    return train | {FRESH: fresh}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=(*TRAIN, FRESH))
    args = p.parse_args()
    import onnxruntime as ort

    ort.set_seed(9171)
    render(1, inventories={args.split: [reply(i, v) for i, v in design()[args.split]]})
