"""Counterfactual English schedule curriculum. Source text and scoring keys stay separate."""

import hashlib
import json
import random
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parents[2] / "work/receptionist"
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
SERVICES = ("office", "clinic", "library")
FIELDS = ("opening", "closing", "room")
SPLITS = ("train", "development", "test")
VOICES = {"train": ("kal", "rms"), "development": ("slt",), "test": ("awb",)}
SIZES = {"train": 192, "development": 40, "test": 48}
PREFIX = {
    "train": (
        "The usual weekday arrangement",
        "On a normal weekday",
        "The regular schedule",
        "Every weekday by default",
    ),
    "development": ("Standard weekday arrangements", "Usually on weekdays"),
    "test": ("The weekday rule for visitors", "Unless an exception appears below"),
}
DAY_FORM = {
    "train": (
        "On {day} only",
        "Exception for {day}",
        "{day} arrangements",
        "For {day} visitors",
    ),
    "development": ("The {day} exception", "Specifically on {day}"),
    "test": ("For visitors arriving on {day}", "{day} follows a different schedule"),
}
FIELD_FORMS = {
    "train": (
        ("opens at {}", "closing time {}", "room {}"),
        ("opening time {}", "closes at {}", "use room {}"),
    ),
    "development": (("opening at {}", "closing at {}", "go to room {}"),),
    "test": (("doors open at {}", "doors close at {}", "report to room {}"),),
}
QUESTIONS = {
    "train": (
        (
            "When does the {site} open on {day}?",
            "When does the {site} close on {day}?",
            "Which room does the {site} use on {day}?",
        ),
        (
            "For {day}, give me the {site} opening time.",
            "For {day}, give me the {site} closing time.",
            "For {day}, give me the {site} room number.",
        ),
        (
            "What time on {day} does the {site} open?",
            "What time on {day} does the {site} close?",
            "What room on {day} is the {site} in?",
        ),
        (
            "Tell me when the {site} opens on {day}.",
            "Tell me when the {site} closes on {day}.",
            "Tell me the room for the {site} on {day}.",
        ),
        (
            "On {day}, what is the opening time for the {site}?",
            "On {day}, what is the closing time for the {site}?",
            "On {day}, which room should I visit for the {site}?",
        ),
    ),
    "development": (
        (
            "I need the opening hour for the {site} on {day}.",
            "I need the closing hour for the {site} on {day}.",
            "I need the room for the {site} on {day}.",
        ),
        (
            "On {day}, when do the doors of the {site} open?",
            "On {day}, when do the doors of the {site} close?",
            "On {day}, what is the room number at the {site}?",
        ),
    ),
    "test": (
        (
            "Could you check when the {site} opens on {day}?",
            "Could you check when the {site} closes on {day}?",
            "Could you check which room the {site} uses on {day}?",
        ),
        (
            "I'm visiting the {site} on {day}. What time do you open?",
            "I'm visiting the {site} on {day}. What time do you close?",
            "I'm visiting the {site} on {day}. Which room should I go to?",
        ),
    ),
}


# Times and room numbers are split by whole value. The target voice may learn how
# to pronounce digits; it receives no service, question, document ID or schedule.
def partition(text):
    bucket = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") % 10
    return "train" if bucket < 7 else "development" if bucket < 8 else "test"


@cache
def inventory(split, field):
    values = (
        [f"{n:03}" for n in range(101, 400)]
        if field == "room"
        else [f"{h:02}:{m:02}" for h in range(7, 19) for m in range(0, 60, 5)]
    )
    return [v for v in values if partition(v) == split]


def questions(split):
    for speaker in VOICES[split]:
        for family, forms in enumerate(QUESTIONS[split]):
            for site, service in enumerate(SERVICES):
                for day, weekday in enumerate(DAYS):
                    for field, form in enumerate(forms):
                        yield {
                            "id": f"{split}-{speaker}-{family}-{site}-{day}-{field}",
                            "split": split,
                            "speaker": speaker,
                            "family": family,
                            "site": site,
                            "day": day,
                            "field": field,
                            "text": form.format(site=service, day=weekday),
                        }


def schedule(
    split, episode, revision, site, *, irrelevant=False, omit_exception_field=False
):
    """Generate independent facts per edition. Spans are accessible only to the scorer/trainer."""
    rng = random.Random(
        f"receptionist-schedule-v1/{split}/{episode}/{revision}/{site}/{irrelevant}"
    )
    forms = rng.choice(FIELD_FORMS[split])
    # Keep the applicable rule stable across a revision while independently resampling values.
    rules = random.Random(f"rules/{split}/{episode}/{site}")
    exceptions = rules.sample(range(len(DAYS)), 3)
    # One field can be absent throughout this document.
    missing = rules.choice([None, None, None, 0, 1, 2])
    omitted = (
        (
            rules.choice(exceptions),
            rules.choice([f for f in range(len(FIELDS)) if f != missing]),
        )
        if omit_exception_field
        else None
    )
    groups = [(-1, rng.choice(PREFIX[split]))] + [
        (d, rng.choice(DAY_FORM[split]).format(day=DAYS[d])) for d in exceptions
    ]
    rng.shuffle(groups)
    records = []
    for day, label in groups:
        fields = [f for f in range(len(FIELDS)) if f != missing and (day, f) != omitted]
        rng.shuffle(fields)
        parts, values = [], {}
        opens, closes = sorted(rng.sample(inventory(split, "opening"), 2))
        assigned = (opens, closes, rng.choice(inventory(split, "room")))
        for field in fields:
            value = assigned[field]
            parts.append(forms[field].format(value))
            values[field] = value
        records.append((day, label + ": " + ", ".join(parts) + ".", values))
    body = " ".join(
        (
            "Visitor information for the " + SERVICES[site] + ".",
            "Please check in at the front counter and keep your appointment confirmation handy.",
            "Each listed day replaces the entire weekday entry, and an omitted detail for that day is unspecified."
            if omit_exception_field
            else "The usual arrangement applies unless there is a separate entry for your day.",
        )
    )
    spans = {}
    for day, sentence, values in records:
        offset = len(body) + 1
        body += " " + sentence
        for field, val in values.items():
            # Opening and closing can have the same written value.
            begin = (
                offset
                + sentence.index(forms[field].format(val))
                + forms[field].index("{}")
            )
            spans[day, field] = (begin, begin + len(val))
    if irrelevant:
        body = "Visitor information. Please keep your ticket and sign in at the lobby. The handbook provides no times or room assignments."
        spans = {}
    keys = {}
    for day in range(len(DAYS)):
        for f in range(len(FIELDS)):
            applicable = day if day in exceptions else -1
            span = spans.get((applicable, f))
            keys[day, f] = (
                None
                if span is None
                else {
                    "span": span,
                    "value": body[slice(*span)],
                    "rule": "default" if applicable == -1 else "exception",
                }
            )
    return body, keys


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    summary = {}
    pools = {}
    for split in SPLITS:
        rows = list(questions(split))
        pools[split] = set(inventory(split, "opening") + inventory(split, "room"))
        summary[split] = {
            "question_scripts": len(rows),
            "caller_voices": VOICES[split],
            "schedule_seeds": SIZES[split],
            "factual_values": len(pools[split]),
        }
        for i in range(SIZES[split]):
            body, keys = schedule(split, i, 1, i % len(SERVICES))
            assert all(
                body[slice(*entry["span"])] in pools[split]
                for entry in keys.values()
                if entry
            )
    assert not any(
        pools[a] & pools[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]
    )
    write_json(ROOT / "data/corpus-design.json", summary)
