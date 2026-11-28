"""Matched English caller voices for learning the weekday of a spoken request."""

import argparse
import fcntl
import json

from src.context import Pack

from .admission import verify_rows
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK
from .listener_review import read
from .more_callers import render_rows
from .retrieval import catalogue

DESIGN = ROOT / "data/weekday-speakers.json"
INDEX = ROOT.parents[2] / "datasets/receptionist-v1"
SPLITS = {
    "fit": "train-weekday",
    "calibration": "calibration-weekday",
    "fresh": "development-weekday",
    "fronted": "development-weekday-fronted",
    "position": "development-weekday-position",
}
FORMS = {
    "fit": (
        (
            "When will the {site} open this {day}?",
            "When will the {site} close this {day}?",
            "Which room should I use for the {site} this {day}?",
        ),
        (
            "On {day} what is the opening time for the {site}?",
            "On {day} what is the closing time for the {site}?",
            "On {day} what room is listed for the {site}?",
        ),
        (
            "Will you check the {day} opening time for the {site}?",
            "Will you check the {day} closing time for the {site}?",
            "Will you check the {day} room number for the {site}?",
        ),
    ),
    "calibration": (
        (
            "Can you tell me when the {site} opens this {day}?",
            "Can you tell me when the {site} closes this {day}?",
            "Can you tell me which room the {site} uses this {day}?",
        ),
    ),
    "fronted": (
        (
            "On {day} what time does the {site} open for visitors?",
            "On {day} what time does the {site} close for visitors?",
            "On {day} which room does the {site} use for visitors?",
        ),
    ),
    "fresh": (
        (
            "What time does the {site} open for visitors on {day}?",
            "What time does the {site} close for visitors on {day}?",
            "Which room does the {site} use for visitors on {day}?",
        ),
    ),
}


def scripts(part):
    cfg = read(DESIGN)
    if part == "position":
        # Each triple uses the same words and handbook. Only the day phrase moves.
        for site, service in enumerate(SERVICES):
            field = (site + 2) % len(FIELDS)
            request = ("opening time", "closing time", "room number")[field]
            first = f"I'm visiting the {service}"
            second = f"and I'd like to know the {request}"
            for day, name in enumerate(DAYS):
                for position, sentence in enumerate(
                    (
                        f"On {name} {first} {second}.",
                        f"{first} on {name} {second}.",
                        f"{first} {second} on {name}.",
                    )
                ):
                    for voice in ("af_sarah", "am_adam"):
                        yield {
                            "id": f"position-{site}-{day}-{position}-{voice}",
                            "site": site,
                            "field": field,
                            "day": day,
                            "family": position,
                            "text": sentence,
                            "speaker": voice,
                            "language": "en",
                            "arms": [],
                            "split": SPLITS[part],
                        }
        return
    for family, forms in enumerate(FORMS[part]):
        for site, service in enumerate(SERVICES):
            for field, form in enumerate(forms):
                if part == "fit":
                    index = (family + site + field) % 3
                    voices = {}
                    for arm, i in (("familiar", 0), ("varied", index)):
                        for pool in ("fit_female", "fit_male"):
                            voices.setdefault(cfg[pool][i], []).append(arm)
                else:
                    voices = {
                        v: [] for v in cfg["fresh" if part == "fronted" else part]
                    }
                for day, name in enumerate(DAYS):
                    for voice, arms in voices.items():
                        yield {
                            "id": f"weekday-{part}-{family}-{site}-{field}-{day}-{voice}",
                            "text": form.format(day=name, site=service),
                            "site": site,
                            "day": day,
                            "field": field,
                            "family": family,
                            "speaker": voice,
                            "split": SPLITS[part],
                            "language": "en",
                            "arms": arms,
                        }


def render(part):
    render_inventory(list(scripts(part)), SPLITS[part])


def render_inventory(rows, split):
    root = WORK / "callers" / split
    root.mkdir(exist_ok=True, parents=True)
    with (root / "render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = {
            r["text"].lower()
            for part in ("train", "train-extra", "development", "development-proposal")
            for r in map(
                json.loads, (INDEX / (part + ".jsonl")).read_text().splitlines()
            )
            if r["role"] == "input"
        }
        if original.intersection(q["text"].lower() for q in rows):
            raise ValueError("Question already exists in an earlier caller panel")
        manifest = root / "manifest.json"
        if not manifest.exists():
            render_rows(rows, root)
        recorded = read(manifest)
        if [{k: r[k] for k in q} for q, r in zip(rows, recorded, strict=True)] != rows:
            raise ValueError("Local caller manifest differs from the planned scripts")
        index = INDEX / (split + ".jsonl")
        if not index.exists():
            contents = []
            for r in recorded:
                entry = {k: r[k] for k in ("text", "split", "language", "sha256")}
                entry.update(
                    role="input",
                    voice="kokoro-v1.0/" + r["speaker"],
                    wav=f"callers/{split}/{r['wav']}",
                )
                contents.append(json.dumps(entry, sort_keys=True))
            staging = index.with_suffix(".jsonl.partial")
            staging.write_text("\n".join(contents) + "\n")
            staging.replace(index)
        verify_rows(split, "input", recorded)


def fresh_cases(split, part="fresh"):
    if split != "development":
        raise ValueError("Only admitted development recordings may run on this panel")
    if part not in ("fresh", "fronted", "position"):
        raise ValueError("Expected a development caller cohort")
    rows = list(scripts(part))
    for site in range(len(SERVICES)):
        for field in range(len(FIELDS)):
            first = read(DESIGN)["first_handbook"] + (site * len(FIELDS) + field) * 1000
            for ep in range(first, first + 1000):
                editions = [catalogue(split, ep, v) for v in (1, 2)]
                facts = [
                    [entries[site][1][d, field] for d in range(len(DAYS))]
                    for _, entries in editions
                ]
                if all(
                    all(group) and len({f["value"] for f in group}) == 4
                    for group in facts
                ) and all(
                    a["value"] != b["value"] for a, b in zip(*facts, strict=True)
                ):
                    break
            else:
                raise ValueError(
                    "Failed to construct two distinct four-value schedules"
                )
            for q in rows:
                if (q["site"], q["field"]) != (site, field):
                    continue
                for i, (pack, gold) in enumerate(editions):
                    src, keys = gold[site]
                    yield (
                        q,
                        ("original", "revised")[i],
                        pack,
                        {
                            "source": src,
                            "version": pack.docs[src]["version"],
                            "scope": pack.scope,
                            "evidence": keys[q["day"], field],
                        },
                    )
                yield (
                    q,
                    "empty",
                    Pack({"scope": pack.scope, "documents": []}),
                    {
                        "source": None,
                        "version": None,
                        "scope": pack.scope,
                        "evidence": None,
                    },
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+", choices=SPLITS)
    for part in p.parse_args().parts:
        render(part)
