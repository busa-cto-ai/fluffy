"""Generated English question manifest and counterbalanced passage design."""

import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("work/matched-grounding")
DESIGN = json.loads((ROOT / "data/design.json").read_text())
DAYS = ("Monday", "Friday")
FACTS = ("seven", "eleven", "unknown")
SEEDS = (17, 29, 43)


def questions(split):
    cfg = DESIGN[split]
    for voice, (family, form), (role, day) in itertools.product(
        cfg["voices"], enumerate(cfg["questions"]), enumerate(DAYS)
    ):
        yield {
            "id": f"{split}-{voice}-{family}-{role}",
            "voice": voice,
            "family": family,
            "role": role,
            "text": form.format(day),
            "split": split,
        }


def passages(split):
    forms = DESIGN[split]["sentences"]
    for family, form in enumerate(forms):
        for swap, reverse in itertools.product(range(2), repeat=2):
            clauses = [
                form.format(day=day, hour=FACTS[i ^ swap]) for i, day in enumerate(DAYS)
            ]
            yield {
                "text": " ".join(clauses[::-1] if reverse else clauses),
                "labels": [swap, 1 ^ swap],
                "family": family,
                "swap": swap,
                "reverse": reverse,
                "kind": "competing",
            }
        for role, fact in itertools.product(range(2), repeat=2):
            labels = [2, 2]
            labels[role] = fact
            yield {
                "text": form.format(day=DAYS[role], hour=FACTS[fact]),
                "labels": labels,
                "family": family,
                "kind": "single",
            }
    unrelated = (
        ("The lobby has a bench.", "Visitors may use the staircase.")
        if split == "train"
        else ("Please use the elevator.", "Visitors sign the book at reception.")
    )
    for s in unrelated:
        yield {"text": s, "labels": [2, 2], "family": -1, "kind": "unrelated"}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    )
