"""Render English development requests from two voices reserved for this study."""

import json

from .corpus import DAYS, SERVICES
from .weekday_speakers import INDEX, render_inventory

SPLIT = "development-field-binding"
SPEAKERS = ("af_nova", "am_onyx")


def requests():
    for voice in SPEAKERS:
        for site, service in enumerate(SERVICES):
            for field, name in enumerate(
                ("opening time", "closing time", "room number")
            ):
                day = (2 * site + field) % len(DAYS)
                yield {
                    "id": f"binding-{site}-{field}-{voice}",
                    "site": site,
                    "day": day,
                    "field": field,
                    "language": "en",
                    "split": SPLIT,
                    "speaker": voice,
                    "text": f"I'm calling about the {service} on {DAYS[day]}. Could you confirm the {name}?",
                }


def render():
    rows = list(requests())
    questions = {r["text"].lower() for r in rows}
    for manifest in INDEX.glob("*.jsonl"):
        if manifest.stem == SPLIT:
            continue
        for line in manifest.read_text().splitlines():
            r = json.loads(line)
            if r["role"] == "input" and (
                r["voice"].split("/")[-1] in SPEAKERS or r["text"].lower() in questions
            ):
                raise ValueError(
                    f"Reserved speaker or wording present in {manifest.name}"
                )
    render_inventory(rows, SPLIT)


if __name__ == "__main__":
    render()
