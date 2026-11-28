"""Synthetic questions for learning whether one or two handbook fields were requested."""

import argparse
import json

from .corpus import ROOT
from .weekday_speakers import render_inventory

TRAIN = "train-hours"
TWIN = "development-hours-respoken"
HUMAN = ROOT.parents[2] / "datasets/receptionist-v1/harper-hours.json"
BOTH = 3
FORMS = (
    (
        "Could I have the opening hour for the {site}?",
        "Could I have the closing hour for the {site}?",
        "Could I have the room number for the {site}?",
        "Could I have the business hours for the {site}?",
    ),
    (
        "Tell me when the {site} starts business.",
        "Tell me when the {site} finishes business.",
        "Tell me which room the {site} uses.",
        "Tell me when the {site} opens and closes.",
    ),
    (
        "I wanted the opening time at your {site}.",
        "I wanted the closing time at your {site}.",
        "I wanted the room assignment at your {site}.",
        "I wanted the hours at your {site}.",
    ),
    (
        "For the {site} which hour do you open?",
        "For the {site} which hour do you close?",
        "For the {site} where should I go?",
        "For the {site} what are your hours of operation?",
    ),
    (
        "When do you open the {site} on Monday?",
        "When do you close the {site} on Monday?",
        "Which room at the {site} should I visit on Monday?",
        "What are the {site} hours on Monday?",
    ),
)


def training():
    for family, forms in enumerate(FORMS):
        for site in ("branch", "office", "clinic", "library"):
            for field, form in enumerate(forms):
                for speaker in ("af_bella", "am_michael"):
                    yield {
                        "id": f"hours-{family}-{site}-{field}-{speaker}",
                        "split": TRAIN,
                        "field": field,
                        "language": "en",
                        "speaker": speaker,
                        "text": form.format(site=site),
                    }


def twins():
    for row in json.loads(HUMAN.read_text())["rows"]:
        yield {
            "id": row["id"],
            "text": row["text"].replace("[noise]", "").strip(),
            "field": BOTH,
            "language": "en",
            "split": TWIN,
            "speaker": "af_aoede",
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("train", "twins"))
    if p.parse_args().part == "train":
        render_inventory(list(training()), TRAIN)
    else:
        rows = list(twins())
        if {r["text"].strip(" .?!").lower() for r in rows} & {
            r["text"].strip(" .?!").lower() for r in training()
        }:
            raise ValueError(
                "An evaluation transcript appears in the training questions"
            )
        render_inventory(rows, TWIN)
