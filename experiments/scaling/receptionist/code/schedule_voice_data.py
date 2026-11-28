"""Prepare complete, single-voice schedule utterances with disjoint train and development times."""

import argparse
import random
from itertools import combinations

from .clause_data import render
from .corpus import inventory
from .voice_text import reply

ANCHORS = (("07:00", "18:05"), ("16:30", "17:50"), ("11:30", "18:05"))


def pairs(split):
    values = inventory(split, "opening")
    options = list(combinations(values, 2))
    rng = random.Random(7029)
    if split == "train":
        # Each admitted clock participates in training before sampling additional pairs.
        base = set(zip(values[::2], values[1::2]))
        if len(values) % 2:
            base.add((values[-2], values[-1]))
        return sorted(
            base | set(rng.sample(sorted(set(options) - base), 384 - len(base)))
        )
    if split == "development":
        if not set(ANCHORS) <= set(options):
            raise ValueError("Previously measured anchors crossed the split boundary")
        return sorted([*ANCHORS, *rng.sample(sorted(set(options) - set(ANCHORS)), 45)])
    raise ValueError("Unknown schedule voice split")


def script(pair):
    return " ".join(reply(i, value) for i, value in enumerate(pair))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "development"))
    split = p.parse_args().split
    import onnxruntime as ort

    ort.set_seed(7030)
    render(
        1,
        inventories={
            split + "-schedule-voice": [script(pair) for pair in pairs(split)]
        },
    )
