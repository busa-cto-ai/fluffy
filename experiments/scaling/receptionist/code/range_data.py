"""Generate original English timetables with occurrence labels separate from the source."""

import random
import re

from .corpus import DAYS, SERVICES, schedule
from .mixed_notices import passages

SIZES = {"train": 1536, "development": 192}
PARENT_BOOK = 2100000


def spelling(minutes, style):
    h, m = divmod(minutes, 60)
    if style == 0:
        return f"{h:02d}:{m:02d}"
    if style == 4 and minutes in (0, 720):
        return "midnight" if minutes == 0 else "noon"
    hour = str(h % 12 or 12)
    fragment = (("." if style == 3 else ":") + f"{m:02d}") if m or style == 2 else ""
    suffix = ("a" if h < 12 else "p") + ("m" if style != 2 else ".m.")
    return (
        hour
        + fragment
        + (" " if style in (2, 4) else "")
        + (suffix.upper() if style == 4 else suffix)
    )


def day_label(days, rng):
    if len(days) == 5:
        return rng.choice(
            [
                "weekdays",
                "Monday to Friday",
                "Monday through Friday",
                "each weekday",
                "Monday–Friday",
            ]
        )
    labels = [DAYS[d] for d in days]
    return (
        ", ".join(labels[:-1]) + " and " + labels[-1] if len(labels) > 1 else labels[0]
    )


def example(split, book, revision=0):
    if split not in SIZES or revision not in (0, 1):
        raise ValueError("Invalid schedule partition or edition")
    rng = random.Random(f"clock-range-layout/{split}/{book}")
    facts = random.Random(f"clock-range-values/{split}/{book}")
    order = list(range(5))
    rng.shuffle(order)
    kind = book % 7
    scope = (
        [order]
        if kind == 1
        else [order[:2], order[2:]]
        if kind == 2
        else [[v] for v in order[: rng.randint(2, 5)]]
    )
    update = book % len(scope)
    repeated = facts.randrange(24) * 60
    lines, labeled, clocks = [], {}, []
    style = rng.randrange(5)
    for group, days in enumerate(scope):
        name = day_label(days, rng)
        op = facts.randrange(96) * 15
        cl = (op + facts.randint(2, 54) * 15) % 1440
        if book % 4 == 0:
            op = repeated
        old = (op + 90) % 1440
        change = (cl + 65) % 1440
        if revision and group == update:
            cl = change

        def mark(value):
            slot = len(clocks)
            clocks.append(spelling(value, style))
            return f"@{slot}@"

        absent = (group + book) % 5 == 0 and kind != 1
        if absent:
            line = rng.choice(
                ["{d}: Closed", "{d} — no service", "Closed on {d}", "{d} unavailable"]
            ).format(d=name)
        else:
            # Format references control order independently of the underlying facts.
            templates = [
                (
                    "{d}: {o} to {c}",
                    "{d}  {o}–{c}",
                    "{d} | {o} - {c}",
                    "{d}: from {o} until {c}",
                ),
                (
                    "Open {o} to {c} on {d}",
                    "Visitor hours on {d} run from {o} until {c}",
                    "{d}, staffed between {o} and {c}",
                ),
                ("{d}: {o}–{c}", "On {d} the counter operates from {o} to {c}"),
                (
                    "On {d} we close at {c} and open at {o}",
                    "Doors shut at {c} on {d}, after opening at {o}",
                ),
                (
                    "The opening on {d} moved from {old} to {o}",
                    "{d}: the former start of {old} has been revised to {o}",
                ),
                ("Service ends at {c} on {d}", "Closing time for {d}: {c}"),
                ("{d} {o} - {c}", "{d}: {o} to {c}"),
            ][kind]
            pattern = rng.choice(templates)
            if split == "development" and book % 3 == 0:
                pattern = (
                    "{d} | hours {o} to {c}"
                    if kind in (0, 1, 2, 6)
                    else "Final admission ends at {c} on {d}"
                    if kind == 5
                    else "Effective {d}, {o} supersedes {old} for opening"
                    if kind == 4
                    else "Closing {c}, opening {o} ({d})"
                )
            line = pattern.format(
                d=name,
                **{
                    s: mark(v)
                    for s, v in [("o", op), ("c", cl), ("old", old)]
                    if "{" + s + "}" in pattern
                },
            )
            for d in days:
                for f, s in enumerate(("o", "c")):
                    if "{" + s + "}" in pattern:
                        slots = re.findall(r"@(\d+)@", line)
                        roles = re.findall(r"\{(o|c|old)\}", pattern)
                        labeled[d * 2 + f] = int(slots[roles.index(s)])
        lines.append(line)
    delim = rng.choice(["\n", "\n", "; ", ". "])
    marked = delim.join(lines)
    chunks, locations = [], {}
    start = length = 0
    for m in re.finditer(r"@(\d+)@", marked):
        i = int(m[1])
        prefix = marked[start : m.start()]
        value = clocks[i]
        length += len(prefix)
        locations[i] = {"span": [length, length + len(value)], "value": value}
        chunks.extend([prefix, value])
        length += len(value)
        start = m.end()
    return {
        "body": "".join(chunks) + marked[start:],
        "gold": [locations[labeled[k]] if k in labeled else None for k in range(10)],
        "title": SERVICES[book % 3].capitalize() + " visitor schedule",
        "book": book,
        "style": kind,
    }


def legacy(split, index):
    if index % 2:
        return next(passages(split, PARENT_BOOK + index, "mixed"))["body"]
    return schedule(split, PARENT_BOOK + index, 1, index % 3)[0]
