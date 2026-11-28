"""Generate service and weekday edits independently of the spoken voice and the branch."""

import random

from .corpus import DAYS
from .range_data import example, spelling
from .range_reader import CLOCK
from .range_scope import support_examples
from .service_pairs import editions

LABELS = {
    "train": (
        (
            "entry for visitors",
            "admission hours",
            "public lobby",
            "drop-in service",
            "building open",
        ),
        (
            "record collections",
            "remote assistance",
            "internal staff only",
            "delivery gate",
            "appointments only",
            "calls to the help line",
        ),
    ),
    "test": (
        ("doors for guests", "walk-in visitors", "visiting the premises"),
        (
            "phone operators",
            "shipping counter",
            "staffed desk only",
            "reserved sessions",
        ),
    ),
}


def multi_service(split, i):
    rng = random.Random(f"joint-hours-services/{split}/{i}")
    public, other = [rng.choice(choices) for choices in LABELS[split]]
    first = rng.randrange(5)
    last = rng.randint(first, 4)
    days = list(range(first, last + 1))
    if i % 4 == 0:
        days = list(range(5))
    calendar = (
        rng.choice(
            ["each weekday", "Monday through Friday", "weekdays", "Monday–Friday"]
        )
        if len(days) == 5
        else DAYS[days[0]]
        if len(days) == 1
        else f"{DAYS[days[0]]} to {DAYS[days[-1]]}"
    )

    def bounds():
        return [
            spelling(rng.randrange(a, b) * 5, rng.randrange(5))
            for a, b in ((72, 144), (144, 242))
        ]

    periods = [bounds(), bounds()]
    if i % 5 == 1:
        periods[1][0] = periods[0][0]
    if i % 9 == 1:
        periods[1] = periods[0].copy()
    for flip in (False, True):
        parts, slots = [], {}
        for j, period in enumerate(periods[: 1 if i % 4 == 2 else 2]):
            is_public = j == int(flip)
            title = public if is_public else other
            a, b = period
            label = calendar
            reverse_order = i % 8 == 7
            segment = (
                f"{title.capitalize()}\n{label}: {a} to {b}",
                f"{label}, {title}, {a}–{b}",
                f"{title.capitalize()}: {a} until {b}, {label}.",
                f"{label} — {title}: {a} through {b}.",
                f"From {a} to {b} on {label} ({title}).",
                f"{title.capitalize()} runs on {label} between {a} and {b}.",
                f"{label}\n{title.capitalize()} | {a} - {b}",
                f"For {title} on {label}, closing is {b} and opening is {a}.",
            )[i % 8]
            if is_public:
                for d in days:
                    slots[2 * d] = 2 * j + int(reverse_order)
                    slots[2 * d + 1] = 2 * j + int(not reverse_order)
            parts.append(segment)
        body = ("\n" if i % 3 else "; ").join(parts)
        spans = [
            {"span": list(m.span()), "value": m.group()} for m in CLOCK.finditer(body)
        ]
        if len(spans) != 2 * len(parts):
            raise ValueError("Clock count changed")
        yield body, [spans[slots[k]] if k in slots else None for k in range(10)]


def examples(split):
    train = split == "train"
    if split not in LABELS:
        raise ValueError(split)
    legacy = "train" if train else "development"
    n = 768 if train else 96
    for k in range(n):
        i = k if train else 8000 + k
        row = example(legacy, i)
        yield row["body"], row["gold"], "ordinary"
        if k % 2 == 0:
            for b, g in support_examples(legacy, i):
                yield b, g, "availability"
            for b, g, _ in editions(split, i):
                yield b, g, "single-day"
        for b, g in multi_service(split, i):
            yield b, g, "service-period"
