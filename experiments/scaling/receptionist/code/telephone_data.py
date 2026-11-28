"""Render reviewed English caller wording on speakers disjoint by training split."""

import argparse
import hashlib
import re

from src.admission import file_hash

from .corpus import WORK
from .hours_data import HUMAN
from .listener_review import read
from .weekday_speakers import INDEX, render_inventory

SOURCE = INDEX / "taskmaster-hours.json"
VOICES = {
    "fit": ("af_bella", "am_michael", "af_sky", "am_echo", "af_jessica", "am_liam"),
    "development": ("af_river", "am_puck"),
}
SPLITS = {"fit": "train-telephone-hours", "development": "development-telephone-hours"}
# Minimal contrasts disambiguate a single boundary even when "hours" is said.
CONTRAST = {
    "fit": (
        ("opening", "For business hours I just need the time you open."),
        ("closing", "On the subject of store hours all I need is the closing time."),
        ("opening", "Regarding your office hours when do you start seeing people?"),
        ("closing", "I know when the branch opens, what time does it shut?"),
        ("opening", "The closing time is clear. What time do the doors open?"),
        ("closing", "I know the opening hours already. What time do you close?"),
        ("room", "Which room do visitors use during business hours?"),
        ("room", "When I visit during office hours which room should I use?"),
        ("hours", "Can I get both ends of the daily schedule please?"),
        ("hours", "From what time until what time can I visit?"),
        ("hours", "Can you give me the first and last times I can come in?"),
        ("hours", "Tell me when the doors unlock and when they lock again."),
    ),
    "development": (
        ("opening", "I have a question about business hours. When does service begin?"),
        ("closing", "About the hours at the desk, how late can I stay?"),
        ("room", "During visiting hours what room do I report to?"),
        ("opening", "I already have the closing time. When can I first get in?"),
        ("closing", "I have the opening time already. When is the last admission?"),
        ("room", "Which room will be available to us in the morning hours?"),
        ("hours", "What is the earliest arrival and the latest departure?"),
        ("hours", "Could I have both times for the daily schedule?"),
        ("hours", "What time can we first enter and when must we be out?"),
        ("hours", "When do you start and finish serving visitors?"),
    ),
}
FIELDS = ("opening", "closing", "room", "hours")


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def scripts(part):
    index = read(SOURCE)
    p = WORK / "taskmaster-2/restaurant-search.json"
    if file_hash(p) != index["source_sha256"]:
        raise ValueError("Taskmaster release differs from reviewed source")
    dialogs = {d["conversation_id"]: d for d in read(p)}
    held = {normalize(r["text"].replace("[noise]", "")) for r in read(HUMAN)["rows"]}
    sets = {
        s: {r["conversation"] for r in index["rows"] if r["split"] == s} for s in SPLITS
    }
    if sets["fit"] & sets["development"]:
        raise ValueError("Overlapping Taskmaster conversations")
    words = set()
    examples = []
    for r in index["rows"]:
        turn = next(
            t
            for t in dialogs[r["conversation"]]["utterances"]
            if t["index"] == r["turn"]
        )
        text = turn["text"]
        if (
            turn["speaker"] != "USER"
            or hashlib.sha256(text.encode()).hexdigest() != r["text_sha256"]
        ):
            raise ValueError("Changed source turn")
        examples.append(
            (r["split"], r["field"], text, r["conversation"] + "-" + str(r["turn"]))
        )
    for split, items in CONTRAST.items():
        examples.extend(
            (split, f, t, f"contrast-{split}-{i}") for i, (f, t) in enumerate(items)
        )
    for i, (split, field, text, key) in enumerate(examples):
        norm = normalize(text)
        if norm in held or norm in words:
            raise ValueError(f"Repeated or held-out utterance: {key}")
        words.add(norm)
        if split != part:
            continue
        voices = VOICES[part]
        selected = (
            (voices[i % len(voices)], voices[(i + 3) % len(voices)])
            if part == "fit"
            else voices
        )
        for v in selected:
            yield {
                "id": f"{key}-{v}",
                "split": SPLITS[part],
                "speaker": v,
                "field": FIELDS.index(field),
                "language": "en",
                "text": text,
                "prompt": key,
            }


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("part", choices=SPLITS)
    part = a.parse_args().part
    render_inventory(list(scripts(part)), SPLITS[part])
