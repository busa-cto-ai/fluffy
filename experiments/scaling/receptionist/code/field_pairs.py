"""English opening/closing minimal pairs with identical speakers and external handbooks."""

import argparse
from itertools import product

from src.context import Pack

from .corpus import DAYS, FIELDS, SERVICES, WORK
from .listener_review import read
from .retrieval import catalogue
from .weekday_speakers import render_inventory

SPLITS = {
    key: split + "-field-" + key
    for key, split in (("paired", "development"), ("short", "train"), ("long", "train"))
}
TRAIN_FORMS = (
    (
        "What is the {field} for the {site} this {day}?",
        "I'm planning a visit this {day} and I need the {field} for the {site}.",
    ),
    (
        "I need the {site} {field} on {day}.",
        "I will be at the {site} on {day} and was wondering about the {field}.",
    ),
)
CLINIC = (
    "On {day} I'm visiting the {site} and I'd like to know the {field}.",
    "I'm visiting the {site} on {day} and I'd like to know the {field}.",
    "I'm visiting the {site} and I'd like to know the {field} on {day}.",
)
TRANSFER = (
    "My appointment at the {site} is on {day} and I'm calling to confirm the {field}."
)
FIELD_PHRASES = ("opening time", "closing time", "room number")


def scripts(part):
    for site, day in product(range(len(SERVICES)), range(len(DAYS))):
        if part == "paired":
            forms = CLINIC if site == 1 else (TRANSFER,)
            speakers = ("af_sarah", "am_adam") if site == 1 else ("af_aoede", "am_eric")
            fields = range(2)
        else:
            forms = [pair[int(part == "long")] for pair in TRAIN_FORMS]
            speakers = ("af_bella", "am_michael")
            fields = range(len(FIELDS))
        for (family, form), speaker, field in product(
            enumerate(forms), speakers, fields
        ):
            yield {
                "id": f"field-{part}-{site}-{day}-{family}-{speaker}-{field}",
                "site": site,
                "day": day,
                "field": field,
                "family": family,
                "speaker": speaker,
                "language": "en",
                "split": SPLITS[part],
                "text": form.format(
                    site=SERVICES[site], day=DAYS[day], field=FIELD_PHRASES[field]
                ),
            }


def verify_originals():
    parent = WORK / "callers/development-weekday-position"
    original = {
        (r["text"], r["speaker"]): r["sha256"]
        for r in read(parent / "manifest.json")
        if r["site"] == 1
    }
    paired = read(WORK / "callers" / SPLITS["paired"] / "manifest.json")
    actual = {
        (r["text"], r["speaker"]): r["sha256"]
        for r in paired
        if r["site"] == 1 and r["field"] == 0
    }
    if len(actual) != 30 or actual != original:
        raise ValueError(
            "Expected the 30 original clinic opening recordings byte for byte"
        )


def cases(split):
    if split != "development":
        raise ValueError("The field panel uses development recordings only")
    questions = list(scripts("paired"))
    for site, day in product(range(len(SERVICES)), range(len(DAYS))):
        # Both members of a pair receive the same two books. Four distinct
        # times make confusion of field and failure to follow revision visible.
        start = 530000 + (site * len(DAYS) + day) * 1000
        for ep in range(start, start + 1000):
            books = [catalogue(split, ep, v) for v in (1, 2)]
            facts = [gold[site][1][day, f] for _, gold in books for f in (0, 1)]
            if all(facts) and len({e["value"] for e in facts}) == 4:
                break
        else:
            raise ValueError("No matched handbook pair")
        for q in questions:
            if (q["site"], q["day"]) != (site, day):
                continue
            for condition, (pack, gold) in zip(
                ("original", "revised"), books, strict=True
            ):
                source, evidence = gold[site]
                yield (
                    q,
                    condition,
                    pack,
                    {
                        "source": source,
                        "version": pack.docs[source]["version"],
                        "scope": pack.scope,
                        "evidence": evidence[day, q["field"]],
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
    p.add_argument("parts", choices=SPLITS, nargs="+")
    for part in p.parse_args().parts:
        render_inventory(list(scripts(part)), SPLITS[part])
        if part == "paired":
            verify_originals()
