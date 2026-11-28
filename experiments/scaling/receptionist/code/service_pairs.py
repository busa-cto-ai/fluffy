"""Generate paired English READs for public access with randomized clock values."""

import random

from .corpus import DAYS
from .range_data import example, spelling
from .range_reader import CLOCK
from .range_scope import support_examples

LABELS = {
    "train": (
        (
            "guest admission",
            "building entry",
            "visitor access",
            "public visiting hours",
        ),
        ("freight intake", "switchboard", "staff badge access", "mail collection"),
    ),
    "calibration": (
        ("guest entry", "walk-in access"),
        ("shipment handling", "after-hours help line"),
    ),
    "test": (
        ("doors open to guests", "hours for people visiting"),
        ("cash collection", "answering enquiries by phone"),
    ),
}


def editions(split, i):
    rng = random.Random(f"public-access/{split}/{i}")
    day = rng.randrange(5)
    public, other = [rng.choice(x) for x in LABELS[split]]
    names = [public, other]
    ranges = []
    for _ in range(2):
        start = rng.randrange(24, 47) * 15
        end = rng.randrange(49, 83) * 15
        ranges.append([spelling(v, rng.randrange(5)) for v in (start, end)])
    if i % 6 == 0:
        ranges[1][0] = ranges[0][0]
    for reverse in (False, True):
        lines = []
        for j, (a, b) in enumerate(ranges[: 1 if i % 3 == 0 else 2]):
            name = names[j ^ reverse]
            day_name = DAYS[day]
            pattern = (
                f"{name.capitalize()} on {day_name}: {a} to {b}",
                f"{day_name}, {a}–{b} ({name})",
                f"On {day_name} the hours for {name} are {a} until {b}.",
                f"{name.capitalize()}\n{day_name} | {a} - {b}",
            )[i % 4]
            lines.append(pattern)
        body = "\n".join(lines)
        spans = [
            {"span": list(m.span()), "value": m.group()} for m in CLOCK.finditer(body)
        ]
        assert len(spans) == 2 * len(lines)
        gold = [None] * 10
        if not reverse or len(lines) == 2:
            first = 2 * int(reverse)
            gold[day * 2 : day * 2 + 2] = spans[first : first + 2]
        yield body, gold, day


def examples(split):
    if split not in LABELS:
        raise ValueError(split)
    training = split == "train"
    original = "train" if training else "development"
    n = 320 if training else 48
    offset = 5000 if split == "test" else 0
    for k in range(n):
        i = k + offset
        row = example(original, i)
        present = [d for d in range(5) if any(row["gold"][d * 2 : d * 2 + 2])]
        day = present[k % len(present)] if present and k % 4 else k % 5
        yield row["body"], row["gold"], day, "schedule"
        if k % 2 == 0:
            for b, g in support_examples(original, i):
                days = [d for d in range(5) if any(g[d * 2 : d * 2 + 2])]
                d = days[k % len(days)] if days and k % 4 else k % 5
                yield b, g, d, "availability"
        for b, g, d in editions(split, i):
            yield b, g, d, "service"
