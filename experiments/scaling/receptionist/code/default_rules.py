"""Matched default and day-specific schedules with counterfactual editions and omissions."""

import argparse
import random
from pathlib import Path

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, inventory
from .evidence import TextWorker, label_bank
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .weekday_states import load

DESIGN = ROOT / "data/default-rules.json"
FIT_NAMES = ("Normal weekday hours", "Weekday schedule", "Regular weekday timetable")
DEV_NAMES = ("Usual weekday arrangements", "The standard schedule on weekdays")
FORMS = {
    "fit": (
        ("opens at {}", "closes at {}", "visit room {}"),
        ("opening time {}", "closing time {}", "use room {}"),
    ),
    "development": (
        ("opening at {}", "closing at {}", "go to room {}"),
        ("doors open at {}", "doors close at {}", "report to room {}"),
    ),
}
FAMILIES = (
    "complete",
    "no-closing",
    "no-opening",
    "no-room",
    "exception",
    "partial-exception",
    "with-archive",
    "archive-only",
)


def document(part, episode, edition, layout):
    if part not in FORMS or layout not in ("default", "daily") or edition not in (1, 2):
        raise ValueError("Unknown study condition")
    split = "train" if part == "fit" else "development"
    design = random.Random(f"default-layout/{part}/{episode}")
    # Editions draw disjoint values. The schedule semantics and ordering remain paired.
    rng = random.Random(f"default-values/{part}/{episode}")
    times = rng.sample(inventory(split, "opening"), 12)
    rooms = rng.sample(inventory(split, "room"), 6)

    def facts(index):
        offset = (edition - 1) * 6 + index * 2
        a, b = sorted(times[offset : offset + 2])
        return {0: a, 1: b, 2: rooms[(edition - 1) * 3 + index]}

    site = SERVICES[episode % len(SERVICES)]
    family = FAMILIES[episode % len(FAMILIES)]
    default, special, archived = (facts(i) for i in range(3))
    if family in FAMILIES[1:4]:
        default.pop({"no-closing": 1, "no-opening": 0, "no-room": 2}[family])
    if family == "partial-exception":
        special.pop(design.randrange(3))
    day = design.randrange(5)
    form = design.choice(FORMS[part])
    columns = list(range(3))
    design.shuffle(columns)
    weekdays = list(range(len(DAYS)))
    design.shuffle(weekdays)
    default_name = design.choice(FIT_NAMES if part == "fit" else DEV_NAMES)
    day_names = (
        ("On {day}", "For {day} visitors")
        if part == "fit"
        else ("Specifically on {day}", "The schedule for {day}")
    )
    day_form = design.choice(day_names)
    # Row identity is used only by the independent span oracle.
    rows = []
    exception = family in ("exception", "partial-exception")
    if family != "archive-only":
        if layout == "default":
            rows.append((-1, default_name, default))
            if exception:
                rows.append((day, day_form.format(day=DAYS[day]), special))
        else:
            for d in weekdays:
                rows.append(
                    (
                        d,
                        day_form.format(day=DAYS[d]),
                        special if exception and day == d else default,
                    )
                )
    if family in ("with-archive", "archive-only"):
        rows.append((-2, "Archived schedule, no longer in effect", archived))
    design.shuffle(rows)
    body = f"Visitor information for the {site}. Please check in at the front counter. "
    if exception:
        body += "A listed day replaces the weekday entry in full. "
    spans = {}
    for slot, name, values in rows:
        body += name + ": "
        for i, f in enumerate([f for f in columns if f in values]):
            if i:
                body += ", "
            phrase = form[f].format(values[f])
            start = len(body) + phrase.index(values[f])
            spans[slot, f] = {
                "value": values[f],
                "span": [start, start + len(values[f])],
            }
            body += phrase
        body += ". "
    gold = {}
    for d in range(5):
        slot = d if layout == "daily" or (exception and d == day) else -1
        for f in range(len(FIELDS)):
            gold[d, f] = spans.get((slot, f))
    return family, site, body.rstrip(), gold


def cache(run, part, device):
    path = run / (part + ".pt")
    cfg = read(DESIGN)
    provenance = {
        "part": part,
        "generator": file_hash(Path(__file__)),
        "design": file_hash(DESIGN),
        "encoder": file_hash(BASE / "modernbert/model.safetensors"),
        "tokenizer": file_hash(BASE / "modernbert/tokenizer.json"),
        "corpus": file_hash(ROOT / "code/corpus.py"),
    }
    if path.exists():
        if load(path)["provenance"] != provenance:
            raise ValueError("Passage inventory changed since encoding")
        return
    worker = TextWorker("modern", device, directory=BASE / "modernbert")
    rows = []
    for ep in range(cfg[part + "_episodes"]):
        for edition in (1, 2):
            for layout in ("default", "daily"):
                family, site, body, gold = document(part, ep, edition, layout)
                x, g, offsets = worker.encode(
                    body, title=site.capitalize() + " visitor schedule"
                )
                row = label_bank(body, gold, x, g, offsets)
                row.update(episode=ep, edition=edition, family=family, layout=layout)
                rows.append(row)
    atomic_save({"rows": rows, "provenance": provenance}, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    for part in ("fit", "development"):
        cache(args.run, part, args.device)
