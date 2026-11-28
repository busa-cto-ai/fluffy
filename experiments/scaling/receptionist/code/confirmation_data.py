"""Produce word-matched confirmations for a frozen single-speaker acoustic study."""

import argparse
import json
import random

from .clause_data import FOLDER, render
from .corpus import WORK, inventory
from .listener_review import read
from .prosody_pairs import prompts
from .short_fact_voice import INDEX
from .teacher import phone_ids
from .voice_text import DIGITS

TRAIN = "train-confirmation-contours"
DEV = "development-confirmation-contours"
# Fix the comparison inventory so future studies can add data without changing these draws.
EARLIER_SPLITS = (
    "train",
    "train-rich",
    "train-clauses",
    "train-intonation",
    "train-carriers",
    "train-phrase-coverage",
    "calibration-short-facts",
    "calibration-clauses",
    "calibration-intonation",
    "development",
    "development-carriers",
    "development-depth-carriers",
    "development-loss-carriers",
    "development-paired-carriers",
    "development-phrase-coverage",
)
FORMS = {
    TRAIN: (
        (
            "We meet at {}",
            "The appointment was for {}",
            "I gave you {}",
            "We can use {}",
        ),
        (
            "I have {}",
            "We heard {}",
            "You gave me {}",
            "I didn't catch {}",
            "We did confirm {}",
            "You did repeat {}",
        ),
    ),
    DEV: (
        ("You can meet me at {}", "You mean to use {}", "That was for {}"),
        ("I'll repeat {}", "You did check {}", "I can spell {}", "We didn't catch {}"),
    ),
}
ENDINGS = (
    "the room number",
    "the time",
    "the day",
    "the information",
    "the appointment time",
    "the number",
    "the last part",
    "the number you gave me",
    "the room you heard",
    "the time we meet",
    "the day we meet",
    "the day for the appointment",
    "the time for the front desk",
    "the last number",
    "the last room number",
    "the time you heard",
    "the day you heard",
    "the appointment information",
)


def scripts():
    reserved = {
        json.loads(line)["text"].casefold().rstrip("?.")
        for split in EARLIER_SPLITS
        for line in (INDEX / (split + ".jsonl")).read_text().splitlines()
    }
    for panel in ("original", "confirmations"):
        reserved.update(t.casefold() for t in prompts(panel))
    lexicon = read(WORK / FOLDER / "lexicon.json")
    groups = {}
    for split, (room_forms, plain_forms) in FORMS.items():
        count = 72 if split == TRAIN else 36
        rooms = [
            "room " + " ".join(DIGITS[int(c)] for c in v)
            for v in inventory("train" if split == TRAIN else "development", "room")
        ]
        rng = random.Random("confirmation-contours-01/" + split)
        words = []
        for forms, endings in ((room_forms, rooms), (plain_forms, ENDINGS)):
            pool = sorted(
                t
                for f in forms
                for ending in endings
                if (t := f.format(ending)).casefold() not in reserved
            )
            words.extend(rng.sample(pool, count))
        reserved.update(t.casefold() for t in words)
        groups[split] = sorted(t + mark for t in words for mark in ".?")
        for text in groups[split]:
            phone_ids(text, lexicon)
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    render(p.parse_args().workers, inventories=scripts())
